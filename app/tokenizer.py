"""Token estimation. Estimates are labelled as estimates everywhere:
provider-reported usage (logged after the call) is the source of truth.
Uses tiktoken when installed (OpenAI models), else a documented heuristic.
"""


def estimate_tokens(text: str, model: str = "") -> dict:
    if not text:
        return {"tokens": 0, "method": "empty"}
    try:
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
        return {"tokens": len(enc.encode(text)), "method": "tiktoken"}
    except ImportError:
        # Heuristic fallback: ~4 chars/token for English, floored by word count.
        # Deliberately rough — that is exactly why actual usage is also logged.
        tokens = max(len(text) // 4, len(text.split()))
        return {"tokens": tokens, "method": "heuristic_chars_div_4"}
