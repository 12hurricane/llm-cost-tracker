"""SDK wrapper (Decision 1): wrap your provider call, we track it.

    tracker = CostTracker()
    client = TrackedClient(tracker, provider="groq", model="llama-3.3-70b-versatile",
                           project_id="hr-rag", user_id="tariq")
    response = client.call(lambda: groq_client.chat.completions.create(...),
                           prompt=prompt_text)

Pre-request: estimate + hard-budget check (blocks before money is spent).
Post-request: provider-reported usage extracted and logged as actual.
No API key is handled or stored by this wrapper.
"""
from .service import CostTracker


class ProviderRejectedError(RuntimeError):
    """Raise/wrap ONLY when the provider definitively rejected the request
    before processing (so it cannot have billed): e.g. validation/auth
    errors confirmed by the provider SDK. This is the one provider-failure
    signal that releases the budget reservation."""


class ProviderOutcomeUnknownError(RuntimeError):
    """The provider call raised and we cannot prove it was not processed
    or billed (timeout, connection reset, lost response, 5xx, generic
    error). The reservation is retained as reconciliation_required and
    still counts against budgets; settle it with real usage, or release
    it via reconcile_reservation(..., "release_confirmed_not_billed",
    confirm_not_billed=True, reason=...) after verifying with the
    provider. The original exception is .original / __cause__."""
    def __init__(self, message, reservation_id, original=None):
        super().__init__(message)
        self.reservation_id = reservation_id
        self.original = original


def reconciliation_reason_code(exc) -> str:
    """Bounded metadata code for an ambiguous provider failure.

    Classification only chooses the persisted reason_code; it never
    affects release behaviour (generic statuses stay ambiguous).
    Raw exception text is never persisted."""
    if isinstance(exc, TimeoutError):
        return "provider_timeout"
    if isinstance(exc, ConnectionError):
        return "connection_error"
    name = type(exc).__name__.lower()
    if "timeout" in name or "timedout" in name:
        return "provider_timeout"
    if "connection" in name or "connect" in name:
        return "connection_error"
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    if isinstance(status, int) and not isinstance(status, bool):
        if status == 408:
            return "provider_timeout"
        if status >= 500:
            return "provider_server_error"
    return "unknown_provider_outcome"


def is_confirmed_rejection(exc) -> bool:
    """True only when `exc` proves the provider did not process/bill.

    Only explicit trusted signals count: ProviderRejectedError, or a
    `provider_rejected=True`/`not_billed=True` attribute asserted by
    the caller's provider integration (a trusted integration
    assertion, not arbitrary user-provided metadata). A generic HTTP
    status_code/status (400/401/403/404/422/429 included) proves
    nothing: it may come from a proxy/intermediary, and the request
    may still have been processed/billed. Everything else (timeouts,
    resets, any status, generic exceptions) is ambiguous and must
    retain the hold."""
    if isinstance(exc, ProviderRejectedError):
        return True
    return getattr(exc, "provider_rejected", None) is True \
        or getattr(exc, "not_billed", None) is True


class UsageUnknownError(RuntimeError):
    """Provider succeeded (may have billed) but usage could not be read.
    The reservation is retained as reconciliation_required; settle it via
    tracker.settle_reservation(reservation_id, ...) once usage is known.
    The provider response is attached as .response."""
    def __init__(self, message, reservation_id, response=None):
        super().__init__(message)
        self.reservation_id = reservation_id
        self.response = response


def extract_usage(response) -> dict:
    """Normalise OpenAI/Groq usage shapes (dict or SDK object)."""
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if usage is None:
        raise ValueError("Provider response has no usage block; cannot log actual cost.")
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    input_tokens = get("prompt_tokens")
    if input_tokens is None:
        input_tokens = get("input_tokens")
    output_tokens = get("completion_tokens")
    if output_tokens is None:
        output_tokens = get("output_tokens")
    cached = 0
    details = get("prompt_tokens_details")
    if details is not None:
        cached = (details.get("cached_tokens") if isinstance(details, dict)
                  else getattr(details, "cached_tokens", 0)) or 0
    if input_tokens is None or output_tokens is None:
        raise ValueError("Provider usage is missing token counts; actual cost unknown.")
    values = (input_tokens, output_tokens, cached)
    if any(isinstance(v, bool) or int(v) != v or int(v) < 0 for v in values):
        raise ValueError("Provider usage token counts are invalid; actual cost unknown.")
    return {"input_tokens": int(input_tokens), "output_tokens": int(output_tokens),
            "cached_input_tokens": int(cached)}


class TrackedClient:
    def __init__(self, tracker: CostTracker, provider, model,
                 project_id="default", user_id="default", tenant_id="default"):
        self.tracker, self.provider, self.model = tracker, provider, model
        self.project_id, self.user_id, self.tenant_id = project_id, user_id, tenant_id
        self.last_log = None

    def call(self, provider_call, prompt="", expected_output_tokens=0):
        estimate = self.tracker.estimate(self.provider, self.model, prompt=prompt,
                                         expected_output_tokens=expected_output_tokens)
        # Hard limits enforced BEFORE the request is sent.
        # Pin the estimate's pricing version on the reservation, so
        # settlement prices actual usage with the same version even if
        # pricing changes while the provider request is in flight.
        reservation = self.tracker.reserve_budget(
            self.project_id, self.user_id, estimate["estimated_cost_usd"],
            tenant_id=self.tenant_id,
            provider=self.provider, model=self.model,
            pricing_version=estimate["pricing_version"])
        try:
            response = provider_call()
        except BaseException as e:
            if isinstance(e, Exception) and is_confirmed_rejection(e):
                # Proven not processed/billed: freeing the hold is safe.
                self.tracker.release_reservation(reservation["id"])
                raise
            # Ambiguous: the provider may have accepted, processed and
            # billed before a timeout/reset/lost response. Retain the
            # hold as reconciliation_required; never release it as free.
            try:
                self.tracker.mark_reconciliation_required(
                    reservation["id"],
                    reason_code=reconciliation_reason_code(e))
            except Exception:
                # Hold stays `reserved` (stale recovery will flag it);
                # still never released. Surface the ambiguity below.
                pass
            if not isinstance(e, Exception):
                raise  # KeyboardInterrupt/SystemExit: hold retained
            raise ProviderOutcomeUnknownError(
                f"Provider call failed ambiguously ({type(e).__name__}: {e}); "
                f"it may have been processed/billed, so reservation "
                f"{reservation['id']} is retained for reconciliation.",
                reservation["id"], original=e) from e
        try:
            usage = extract_usage(response)
        except Exception as e:
            # Provider succeeded and may have billed: do NOT release.
            self.tracker.mark_reconciliation_required(
                reservation["id"],
                reason_code="unknown_provider_outcome")
            raise UsageUnknownError(
                f"Provider request succeeded but usage is unknown; reservation "
                f"{reservation['id']} retained for reconciliation.",
                reservation["id"], response=response) from e
        try:
            self.last_log = self.tracker.settle_reservation(
                reservation["id"], self.provider, self.model,
                estimated_input_tokens=estimate["estimated_input_tokens"],
                estimated_cost=estimate["estimated_cost_usd"], **usage)
        except Exception as e:
            # Provider billed and usage is known, but recording it failed:
            # retain the hold so the spend cannot vanish from accounting.
            try:
                self.tracker.mark_reconciliation_required(
                    reservation["id"], reason_code="settlement_failure")
            except Exception:
                pass
            err = UsageUnknownError(
                f"Provider usage {usage} could not be recorded ({e}); "
                f"reservation {reservation['id']} retained for reconciliation.",
                reservation["id"], response=response)
            err.usage = usage
            raise err from e
        return response
