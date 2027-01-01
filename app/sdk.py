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
    return {"input_tokens": int(input_tokens or 0), "output_tokens": int(output_tokens or 0),
            "cached_input_tokens": int(cached)}


class TrackedClient:
    def __init__(self, tracker: CostTracker, provider, model,
                 project_id="default", user_id="default"):
        self.tracker, self.provider, self.model = tracker, provider, model
        self.project_id, self.user_id = project_id, user_id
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
            provider=self.provider, model=self.model,
            pricing_version=estimate["pricing_version"])
        try:
            response = provider_call()
            usage = extract_usage(response)
        except Exception:
            self.tracker.release_reservation(reservation["id"])  # failed call: hold freed
            raise
        self.last_log = self.tracker.settle_reservation(
            reservation["id"], self.provider, self.model,
            estimated_input_tokens=estimate["estimated_input_tokens"],
            estimated_cost=estimate["estimated_cost_usd"], **usage)
        return response
