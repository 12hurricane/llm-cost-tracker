"""v0.9.1: only confirmed provider rejections release the hold;
ambiguous failures (timeout/reset/5xx/generic) retain it as
reconciliation_required so possibly-billed spend cannot vanish."""
from decimal import Decimal

import pytest

from app.sdk import (ProviderOutcomeUnknownError, ProviderRejectedError,
                     TrackedClient, UsageUnknownError, is_confirmed_rejection)
from app.service import CostTracker
from app.store import make_session_factory


def setup(limit="0.01"):
    t = CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    t.set_budget("project", "p", limit, hard_limit=True)
    return t, TrackedClient(t, "openai", "gpt-4o-mini",
                            project_id="p", user_id="u")


def reserved(t):
    return Decimal(t.check_budget("p", "u")["checks"][0]["reserved_usd"])


class StatusError(RuntimeError):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize("exc", [
    TimeoutError("read timed out"), ConnectionResetError("reset by peer"),
    ConnectionError("connection dropped"), RuntimeError("down"),
    StatusError(500), StatusError(502), StatusError(503), StatusError(408),
    StatusError(409),
    # A generic status alone never proves not-billed (may come from a
    # proxy/intermediary): even classic rejection codes stay ambiguous.
    StatusError(400), StatusError(401), StatusError(403), StatusError(404),
    StatusError(422), StatusError(429),
])
def test_ambiguous_failure_retains_hold(exc):
    t, c = setup()
    def boom():
        raise exc
    with pytest.raises(ProviderOutcomeUnknownError) as err:
        c.call(boom, prompt="hello", expected_output_tokens=1000)
    assert err.value.original is exc and err.value.__cause__ is exc
    assert reserved(t) > 0  # still counts against the hard budget
    with pytest.raises(ValueError):  # not releasable as if free
        t.release_reservation(err.value.reservation_id)
    # ...but settleable once real usage is known
    log = t.settle_reservation(err.value.reservation_id,
                               "openai", "gpt-4o-mini", 100, 10)
    assert log["reservation"]["status"] == "settled" and reserved(t) == 0


@pytest.mark.parametrize("exc", [ProviderRejectedError("invalid")])
def test_confirmed_rejection_releases_hold(exc):
    t, c = setup()
    def boom():
        raise exc
    with pytest.raises(type(exc)):
        c.call(boom, prompt="hello", expected_output_tokens=1000)
    assert reserved(t) == 0 and t.spending("project", "p")["requests"] == 0


def test_explicit_not_billed_marker_and_classification():
    t, c = setup()
    exc = RuntimeError("rejected by provider")
    exc.not_billed = True
    assert is_confirmed_rejection(exc)
    assert not is_confirmed_rejection(TimeoutError())
    assert not is_confirmed_rejection(StatusError(500))
    for code in (400, 401, 403, 404, 422, 429):
        assert not is_confirmed_rejection(StatusError(code))
        alt = RuntimeError("http")
        alt.status = code  # `status` spelling is equally untrusted
        assert not is_confirmed_rejection(alt)
    with pytest.raises(RuntimeError):
        c.call(lambda: (_ for _ in ()).throw(exc), prompt="hi",
               expected_output_tokens=1000)
    assert reserved(t) == 0


def test_ambiguous_hold_releasable_only_with_confirmed_not_billed():
    t, c = setup()
    with pytest.raises(ProviderOutcomeUnknownError) as err:
        c.call(lambda: (_ for _ in ()).throw(TimeoutError("lost")),
               prompt="hi", expected_output_tokens=1000)
    rid = err.value.reservation_id
    with pytest.raises(ValueError):  # no confirmation -> no release
        t.reconcile_reservation(rid, "release_confirmed_not_billed",
                                reason="checked")
    out = t.reconcile_reservation(rid, "release_confirmed_not_billed",
                                  confirm_not_billed=True,
                                  reason="provider confirmed no charge")
    assert out["status"] == "released" and reserved(t) == 0


def test_interrupt_retains_hold_and_reraises():
    t, c = setup()
    with pytest.raises(KeyboardInterrupt):
        c.call(lambda: (_ for _ in ()).throw(KeyboardInterrupt()),
               prompt="hi", expected_output_tokens=1000)
    assert reserved(t) > 0


def test_settlement_failure_retains_hold_with_usage():
    t, c = setup("10")
    real_settle = t.settle_reservation
    t.settle_reservation = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("db write failed"))
    resp = {"usage": {"prompt_tokens": 100, "completion_tokens": 10}}
    with pytest.raises(UsageUnknownError) as err:
        c.call(lambda: resp, prompt="hi")
    assert err.value.usage == {"input_tokens": 100, "output_tokens": 10,
                               "cached_input_tokens": 0}
    assert reserved(t) > 0
    t.settle_reservation = real_settle
    log = t.settle_reservation(err.value.reservation_id,
                               "openai", "gpt-4o-mini", 100, 10)
    assert log["reservation"]["status"] == "settled"
