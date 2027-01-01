from decimal import Decimal

import pytest

from app.cost import calculate_cost
from app.pricing import PricingStore, UnknownModelError
from app.sdk import TrackedClient, extract_usage
from app.service import BudgetExceededError, CostTracker
from app.store import make_session_factory


@pytest.fixture()
def tracker():
    return CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))


# R1 estimation + core calculation
def test_calculate_cost_exact():
    price = PricingStore().current("openai", "gpt-4o-mini")  # 0.15 / 0.60 per 1M
    assert calculate_cost(price, 1_000_000, 1_000_000) == Decimal("0.75000000")
    assert calculate_cost(price, 1000, 500) == Decimal("0.00045000")


def test_cached_tokens_cheaper():
    price = PricingStore().current("openai", "gpt-4o-mini")
    plain = calculate_cost(price, 100_000, 0)
    cached = calculate_cost(price, 100_000, 0, cached_input_tokens=100_000)
    assert cached < plain


def test_estimate_labels_method(tracker):
    est = tracker.estimate("groq", "llama-3.3-70b-versatile",
                           prompt="Explain RAG in one sentence.", expected_output_tokens=100)
    assert est["estimated_input_tokens"] > 0
    assert Decimal(est["estimated_cost_usd"]) > 0
    assert "Estimate only" in est["note"]


def test_unknown_model_rejected(tracker):
    with pytest.raises(UnknownModelError):
        tracker.estimate("openai", "no-such-model", prompt="hi")


# R2 actual usage + estimate-vs-actual
def test_log_usage_actual_and_diff(tracker):
    log = tracker.log_usage("openai", "gpt-4o-mini", 1000, 500,
                            project_id="demo", user_id="tariq", estimated_cost="0.001")
    assert log["actual_cost_usd"] == "0.00045000"
    assert log["estimate_vs_actual_usd"] == "-0.00055000"
    spend = tracker.spending("project", "demo")
    assert spend["requests"] == 1 and spend["input_tokens"] == 1000


# R3 pricing history pinned on logs
def test_pricing_version_preserved(tracker):
    before = tracker.log_usage("groq", "llama-3.1-8b-instant", 1_000_000, 0)
    tracker.pricing.add_version("groq", "llama-3.1-8b-instant", "0.10", "0.16")
    after = tracker.log_usage("groq", "llama-3.1-8b-instant", 1_000_000, 0)
    assert before["pricing_version"] == 1 and before["actual_cost_usd"] == "0.05000000"
    assert after["pricing_version"] == 2 and after["actual_cost_usd"] == "0.10000000"
    assert len(tracker.pricing.history("groq", "llama-3.1-8b-instant")) == 2


# R6 budgets: soft alerts + hard block
def test_soft_budget_alerts(tracker):
    tracker.set_budget("project", "demo", "0.001", hard_limit=False)
    log = tracker.log_usage("openai", "gpt-4o", 1000, 1000, project_id="demo")  # $0.0125
    thresholds = {a["threshold_pct"] for a in log["alerts_triggered"]}
    assert thresholds == {50, 80, 100}
    again = tracker.log_usage("openai", "gpt-4o", 1000, 1000, project_id="demo")
    assert again["alerts_triggered"] == []  # no duplicate alerts


def test_hard_budget_blocks_pre_request(tracker):
    tracker.set_budget("project", "demo", "0.001", hard_limit=True)
    check = tracker.check_budget("demo", estimated_cost="0.01")
    assert check["allowed"] is False
    with pytest.raises(BudgetExceededError):
        tracker.enforce_budget("demo", estimated_cost="0.01")


# SDK wrapper: estimate -> enforce -> call -> log actual
def test_sdk_wrapper_logs_actual(tracker):
    client = TrackedClient(tracker, "groq", "llama-3.3-70b-versatile",
                           project_id="hr-rag", user_id="tariq")
    fake = lambda: {"usage": {"prompt_tokens": 2000, "completion_tokens": 300}}
    assert client.call(fake, prompt="What is leave carryover?") == fake()
    assert client.last_log["input_tokens"] == 2000
    assert tracker.spending("project", "hr-rag")["requests"] == 1


def test_sdk_wrapper_hard_limit_never_calls_provider(tracker):
    tracker.set_budget("project", "hr-rag", "0.00000001", hard_limit=True)
    client = TrackedClient(tracker, "groq", "llama-3.3-70b-versatile", project_id="hr-rag")
    called = []
    with pytest.raises(BudgetExceededError):
        client.call(lambda: called.append(1), prompt="hello world this is a prompt",
                    expected_output_tokens=1000)
    assert called == []


def test_extract_usage_openai_cached():
    usage = extract_usage({"usage": {"prompt_tokens": 100, "completion_tokens": 10,
                                     "prompt_tokens_details": {"cached_tokens": 40}}})
    assert usage == {"input_tokens": 100, "output_tokens": 10, "cached_input_tokens": 40}
